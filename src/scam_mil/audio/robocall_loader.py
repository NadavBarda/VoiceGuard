"""Real telephony robocall audio loader for `wspr-ncsu/robocall-audio-dataset`.

The dataset (https://github.com/wspr-ncsu/robocall-audio-dataset) holds ~1.4k FTC
Project Point of No Entry robocall recordings, converted to 16 kHz mono PCM WAV, plus a
`metadata.csv` with columns `file_name, language, transcript, case_details, case_pdf`.
The `transcript` column was produced by Whisper `medium`, so it is a *silver* reference:
WER measured against it is agreement with a larger Whisper model, not with human labels.

Every recording is a suspected illegal robocall, so all samples carry `label=1`; the
`case_details` column (the FTC letter / carrier case) is used as the campaign id.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROBOCALL_REPO = "wspr-ncsu/robocall-audio-dataset"
ROBOCALL_RAW_BASE = f"https://raw.githubusercontent.com/{ROBOCALL_REPO}/main/"
ROBOCALL_METADATA_FILE = "metadata.csv"
MANIFEST_FILE = "manifest.json"
MANIFEST_VERSION = 1
_AUDIO_SUFFIXES: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".amr")
_HTTP_HEADERS = {"User-Agent": "scam-mil-robocall-loader/0.1"}


@dataclass(frozen=True)
class RobocallSample:
    sample_id: str
    audio_path: Path | None
    reference_transcript: str | None
    label: int
    campaign: str
    source: str = "wspr_ncsu_robocall"

    def to_dict(self, relative_to: Path | None = None) -> dict[str, Any]:
        audio: str | None = None
        if self.audio_path is not None:
            path = self.audio_path
            if relative_to is not None:
                try:
                    path = path.resolve().relative_to(relative_to.resolve())
                except ValueError:
                    path = self.audio_path
            audio = path.as_posix()
        return {
            "sample_id": self.sample_id,
            "audio_path": audio,
            "reference_transcript": self.reference_transcript,
            "label": int(self.label),
            "campaign": self.campaign,
            "source": self.source,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], base_dir: Path | None = None
    ) -> RobocallSample:
        audio_raw = data.get("audio_path")
        audio_path: Path | None = None
        if audio_raw:
            audio_path = Path(audio_raw)
            if not audio_path.is_absolute() and base_dir is not None:
                audio_path = base_dir / audio_path
        return cls(
            sample_id=str(data["sample_id"]),
            audio_path=audio_path,
            reference_transcript=data.get("reference_transcript"),
            label=int(data.get("label", 1)),
            campaign=str(data.get("campaign", "unknown")),
            source=str(data.get("source", "wspr_ncsu_robocall")),
        )


# ---------------------------------------------------------------------------
# Audio validation & metadata parsing
# ---------------------------------------------------------------------------


def is_valid_audio_file(path: Path | None) -> bool:
    """Cheap integrity check: file exists, is non-empty and (for WAV) has a RIFF/WAVE header."""
    if path is None or not path.is_file():
        return False
    try:
        size = path.stat().st_size
        if size == 0:
            return False
        if path.suffix.lower() == ".wav":
            with path.open("rb") as fh:
                header = fh.read(12)
            return size > 44 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False
    return True


def _sample_id_from_file_name(file_name: str) -> str:
    stem = Path(file_name).stem
    return stem.removesuffix("_normalized")


def parse_robocall_metadata_csv(
    metadata_csv: Path,
    language: str | None = "en",
) -> list[dict[str, str]]:
    """Read `metadata.csv` rows, optionally keeping only one Whisper-detected language."""
    rows: list[dict[str, str]] = []
    with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            file_name = (row.get("file_name") or "").strip()
            if not file_name:
                continue
            if language is not None and (row.get("language") or "").strip() not in (
                "",
                language,
            ):
                continue
            rows.append({k: (v or "").strip() for k, v in row.items() if k is not None})
    return rows


def _row_campaign(row: dict[str, str]) -> str:
    return row.get("case_details") or row.get("campaign") or "unknown"


def _row_label(row: dict[str, str]) -> int:
    raw = row.get("label", "")
    try:
        return int(raw) if raw != "" else 1
    except ValueError:
        return 1


def select_stratified_subset(
    rows: Sequence[dict[str, str]],
    max_samples: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Deterministic campaign-stratified subset: seeded round-robin across campaigns.

    Each campaign contributes one call per round, so small campaigns are fully represented
    before large campaigns dominate the budget. The output is independent of input order.
    """
    if max_samples <= 0:
        return []
    by_campaign: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["file_name"]):
        by_campaign[_row_campaign(row)].append(row)

    gen = random.Random(seed)
    campaigns = sorted(by_campaign)
    gen.shuffle(campaigns)
    for name in campaigns:
        gen.shuffle(by_campaign[name])

    selected: list[dict[str, str]] = []
    depth = 0
    while len(selected) < max_samples:
        progressed = False
        for name in campaigns:
            bucket = by_campaign[name]
            if depth < len(bucket):
                selected.append(bucket[depth])
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
        depth += 1
    return selected


# ---------------------------------------------------------------------------
# Manifest persistence
# ---------------------------------------------------------------------------


def save_robocall_manifest(
    samples: Sequence[RobocallSample],
    manifest_path: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "dataset": ROBOCALL_REPO,
        **(extra or {}),
        "num_samples": len(samples),
        "samples": [s.to_dict(relative_to=manifest_path.parent) for s in samples],
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_path


def _read_manifest_payload(manifest_path: Path) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):  # bare list of sample dicts
        payload = {"samples": payload}
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise TypeError(f"Malformed robocall manifest: {manifest_path}")
    return payload


def load_robocall_manifest(
    manifest_path: Path, require_audio: bool = False
) -> list[RobocallSample]:
    """Load samples from a persisted `manifest.json` (relative audio paths resolve to its folder).

    Samples whose audio is missing or corrupt keep `audio_path=None` (text-only use is still
    possible) unless `require_audio=True`, in which case they are dropped. Either way the
    number of affected samples is logged.
    """
    manifest_path = Path(manifest_path)
    payload = _read_manifest_payload(manifest_path)
    samples: list[RobocallSample] = []
    bad_audio = 0
    for item in payload["samples"]:
        sample = RobocallSample.from_dict(item, base_dir=manifest_path.parent)
        if sample.audio_path is not None and not is_valid_audio_file(sample.audio_path):
            bad_audio += 1
            if require_audio:
                continue
            sample = _replace_audio(sample, None)
        elif sample.audio_path is None and require_audio:
            bad_audio += 1
            continue
        samples.append(sample)
    if bad_audio:
        logger.warning(
            "Robocall manifest %s: %d/%d samples have missing or corrupt audio (%s).",
            manifest_path,
            bad_audio,
            len(payload["samples"]),
            "skipped" if require_audio else "kept text-only",
        )
    return samples


def _replace_audio(sample: RobocallSample, audio_path: Path | None) -> RobocallSample:
    return RobocallSample(
        sample_id=sample.sample_id,
        audio_path=audio_path,
        reference_transcript=sample.reference_transcript,
        label=sample.label,
        campaign=sample.campaign,
        source=sample.source,
    )


# ---------------------------------------------------------------------------
# Offline local directory loader
# ---------------------------------------------------------------------------


def _iter_audio_files(audio_dir: Path) -> Iterable[Path]:
    for path in sorted(audio_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _AUDIO_SUFFIXES:
            yield path


def load_robocall_from_directory(
    audio_dir: Path,
    metadata_csv: Path | None = None,
    language: str | None = "en",
    include_right_channel: bool = False,
) -> list[RobocallSample]:
    """Build samples from local audio files (offline runs, tests, or a manual git clone).

    With `metadata_csv` (the dataset's `metadata.csv` or any CSV with `file_name` and
    optional `transcript`, `case_details`/`campaign`, `label` columns) rows are matched
    to files by basename. Without it every audio file becomes a sample, with a sidecar
    `<stem>.txt` used as reference transcript when present and the parent folder name as
    campaign. Missing/corrupt files are skipped and the count is logged.
    """
    audio_dir = Path(audio_dir)
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Robocall audio directory not found: {audio_dir}")

    files_by_name: dict[str, Path] = {}
    for path in _iter_audio_files(audio_dir):
        if not include_right_channel and path.stem.endswith("_right"):
            continue
        files_by_name.setdefault(path.name, path)

    samples: list[RobocallSample] = []
    skipped = 0
    if metadata_csv is not None:
        rows = parse_robocall_metadata_csv(Path(metadata_csv), language=language)
        for row in rows:
            name = Path(row["file_name"]).name
            path = files_by_name.get(name)
            if path is None or not is_valid_audio_file(path):
                skipped += 1
                continue
            samples.append(
                RobocallSample(
                    sample_id=_sample_id_from_file_name(name),
                    audio_path=path,
                    reference_transcript=row.get("transcript") or None,
                    label=_row_label(row),
                    campaign=_row_campaign(row),
                )
            )
        total = len(rows)
    else:
        for path in files_by_name.values():
            if not is_valid_audio_file(path):
                skipped += 1
                continue
            sidecar = path.with_suffix(".txt")
            transcript = (
                sidecar.read_text(encoding="utf-8").strip()
                if sidecar.is_file()
                else None
            )
            campaign = path.parent.name if path.parent != audio_dir else "unknown"
            samples.append(
                RobocallSample(
                    sample_id=_sample_id_from_file_name(path.name),
                    audio_path=path,
                    reference_transcript=transcript or None,
                    label=1,
                    campaign=campaign,
                    source="local_directory",
                )
            )
        total = len(files_by_name)

    if skipped:
        logger.warning(
            "Robocall directory %s: skipped %d/%d entries with missing or corrupt audio.",
            audio_dir,
            skipped,
            total,
        )
    return samples


# ---------------------------------------------------------------------------
# Remote download with local caching
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path, timeout: float = 60.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dest)


def _manifest_matches(
    payload: dict[str, Any], max_samples: int, seed: int, download_audio: bool
) -> bool:
    return (
        payload.get("version") == MANIFEST_VERSION
        and payload.get("max_samples") == max_samples
        and payload.get("seed") == seed
        and (payload.get("download_audio") or not download_audio)
    )


def load_robocall_dataset(
    cache_dir: Path = Path("data/external/robocall"),
    max_samples: int = 150,
    download_audio: bool = True,
    seed: int = 42,
    language: str | None = "en",
    raw_base_url: str = ROBOCALL_RAW_BASE,
    timeout: float = 60.0,
) -> list[RobocallSample]:
    """Download (once) and load a campaign-stratified subset of the robocall dataset.

    - `metadata.csv` and the selected `audio-wav-16khz/*.wav` files are cached under
      `cache_dir`; a `manifest.json` records the deterministic selection so later runs
      are fully offline and reproducible.
    - Audio that fails to download or is corrupt is excluded (when `download_audio=True`)
      and the skipped count is logged; with `download_audio=False` samples are text-only
      (`audio_path=None`) and only carry the Whisper-medium reference transcript.
    """
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / MANIFEST_FILE
    if manifest_path.is_file():
        try:
            payload = _read_manifest_payload(manifest_path)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Ignoring unreadable robocall manifest %s: %s", manifest_path, exc
            )
        else:
            if _manifest_matches(payload, max_samples, seed, download_audio):
                samples = load_robocall_manifest(
                    manifest_path, require_audio=download_audio
                )
                if not download_audio:
                    samples = [_replace_audio(s, None) for s in samples]
                if len(samples) == payload.get("num_samples", len(samples)):
                    logger.info(
                        "Loaded %d robocall samples from cache %s",
                        len(samples),
                        manifest_path,
                    )
                    return samples
                logger.info(
                    "Cached robocall audio incomplete; re-validating downloads."
                )

    metadata_path = cache_dir / ROBOCALL_METADATA_FILE
    if not metadata_path.is_file():
        logger.info("Downloading robocall metadata from %s", raw_base_url)
        _download(raw_base_url + ROBOCALL_METADATA_FILE, metadata_path, timeout=timeout)

    rows = parse_robocall_metadata_csv(metadata_path, language=language)
    # Over-select so failed downloads can be replaced while keeping stratification.
    candidate_budget = (
        max_samples
        if not download_audio
        else min(len(rows), max_samples + max(10, max_samples // 5))
    )
    candidates = select_stratified_subset(rows, candidate_budget, seed=seed)

    samples: list[RobocallSample] = []
    skipped = 0
    for row in candidates:
        if len(samples) >= max_samples:
            break
        rel = row["file_name"]
        audio_path: Path | None = None
        if download_audio:
            audio_path = cache_dir / rel
            if not is_valid_audio_file(audio_path):
                try:
                    _download(raw_base_url + rel, audio_path, timeout=timeout)
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    logger.debug("Failed to download %s: %s", rel, exc)
                if not is_valid_audio_file(audio_path):
                    skipped += 1
                    continue
        samples.append(
            RobocallSample(
                sample_id=_sample_id_from_file_name(rel),
                audio_path=audio_path,
                reference_transcript=row.get("transcript") or None,
                label=_row_label(row),
                campaign=_row_campaign(row),
            )
        )

    if skipped:
        logger.warning(
            "Robocall download: skipped %d recordings with missing or corrupt audio (%d loaded).",
            skipped,
            len(samples),
        )
    save_robocall_manifest(
        samples,
        manifest_path,
        extra={
            "max_samples": max_samples,
            "seed": seed,
            "language": language,
            "download_audio": download_audio,
            "skipped_audio": skipped,
            "num_campaigns": len({s.campaign for s in samples}),
        },
    )
    return samples
