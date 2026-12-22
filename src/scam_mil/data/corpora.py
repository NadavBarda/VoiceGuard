"""Multi-corpus dataset adapters with schema normalization and corpus-level EDA.

Supported corpora (all normalized into :class:`CorpusRecord`):

* ``bothbosu``   – ``BothBosu/scam-dialogue`` (multi-turn, ``caller:``/``receiver:`` tagged).
                   The Hugging Face ``test`` split is returned untouched as frozen holdout.
* ``menaattia``  – ``menaattia/phone-scam-dataset`` (short multi-turn dialogues, columns
                   ``dialogue`` / ``label``; no scenario-type column, published ``train`` and
                   ``test`` splits are merged so the pipeline can re-split leak-free).
* ``fraud_call`` – ``harshvardhansgupta/Fraud_Call_Detection`` ``main_dataset_fcd.txt``
                   (single-utterance, un-diarized ``fraud``/``normal`` lines; mostly
                   tab-separated but a minority uses runs of spaces as the separator).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import statistics
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scam_mil.data.dataset import DialogueRecord
from scam_mil.data.preprocessing import format_dialogue

SOURCE_BOTHBOSU = "bothbosu"
SOURCE_MENAATTIA = "menaattia"
SOURCE_FRAUD_CALL = "fraud_call"

FRAUD_CALL_REPO = "harshvardhansgupta/Fraud_Call_Detection"
FRAUD_CALL_KNOWN_FILES: tuple[str, ...] = (
    "main_dataset_fcd.txt",
    "fraud_call.file",
    "fraud_call.csv",
    "fraud_call.txt",
)
_FRAUD_CALL_BRANCHES: tuple[str, ...] = ("main", "master")

_TEXT_COLUMN_CANDIDATES: tuple[str, ...] = (
    "dialogue",
    "dialog",
    "conversation",
    "transcript",
    "text",
    "content",
    "message",
    "utterance",
    "sentence",
)
_LABEL_COLUMN_CANDIDATES: tuple[str, ...] = (
    "label",
    "labels",
    "is_scam",
    "scam",
    "is_fraud",
    "fraud",
    "class",
    "target",
    "category",
)
_TYPE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "type",
    "scam_type",
    "scenario",
    "topic",
    "category",
    "subcategory",
)

_POSITIVE_LABELS = frozenset(
    {"1", "scam", "fraud", "spam", "phishing", "malicious", "true", "yes", "positive", "fraudulent"}
)
_NEGATIVE_LABELS = frozenset(
    {"0", "normal", "benign", "legitimate", "legit", "ham", "false", "no", "negative", "non-scam", "not_scam", "safe"}
)

# Speaker aliases normalized to the canonical `caller:` / `receiver:` tags used by parse_turns.
_CALLER_ALIAS_RE = re.compile(
    r"(?i)(?:^|(?<=[\s.!?\"'”’)]))(?:caller|scammer|fraudster|agent|speaker\s*(?:1|a)|person\s*(?:1|a))\s*:\s*"
)
_RECEIVER_ALIAS_RE = re.compile(
    r"(?i)(?:^|(?<=[\s.!?\"'”’)]))(?:receiver|victim|customer|recipient|callee|speaker\s*(?:2|b)|person\s*(?:2|b))\s*:\s*"
)

_FRAUD_LINE_RE = re.compile(
    r"^\s*[\"']?(?P<label>fraud|normal|scam|ham|spam|benign|legitimate|0|1)[\"']?\s*(?:\t|,|;|\s{1,})\s*(?P<text>.+?)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CorpusRecord:
    idx: int
    dialogue: str
    label: int
    type: str
    source: str
    word_count: int = 0

    def to_dialogue_record(self) -> DialogueRecord:
        return DialogueRecord(idx=self.idx, dialogue=self.dialogue, label=self.label, type=self.type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "dialogue": self.dialogue,
            "label": self.label,
            "type": self.type,
            "source": self.source,
            "word_count": self.word_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CorpusRecord:
        return cls(
            idx=int(raw["idx"]),
            dialogue=str(raw["dialogue"]),
            label=int(raw["label"]),
            type=str(raw["type"]),
            source=str(raw["source"]),
            word_count=int(raw.get("word_count", 0)),
        )


# --------------------------------------------------------------------------------------
# Normalization helpers
# --------------------------------------------------------------------------------------


def count_spoken_words(dialogue: str) -> int:
    """Spoken-word count, invariant to inline `caller:` / `receiver:` tags."""
    return format_dialogue(dialogue, speaker_mode="keep", drop_tags=True).num_words


def normalize_label(value: Any) -> int | None:
    """Map heterogeneous label encodings to {0, 1}; returns None for unknown/missing values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if math.isnan(value):
            return None
        iv = int(value)
        return iv if iv in (0, 1) and float(iv) == float(value) else None
    key = str(value).strip().strip("\"'").lower().replace(" ", "_")
    if key in _POSITIVE_LABELS:
        return 1
    if key in _NEGATIVE_LABELS or key in {"non_scam", "not-scam"}:
        return 0
    return None


def normalize_dialogue_text(text: str) -> str:
    """Unicode-normalize, collapse whitespace, and canonicalize speaker tags where present."""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""
    cleaned = _CALLER_ALIAS_RE.sub("caller: ", cleaned)
    cleaned = _RECEIVER_ALIAS_RE.sub("receiver: ", cleaned)
    return " ".join(cleaned.split())


def _pick_column(columns: Sequence[str], candidates: Sequence[str], exclude: Iterable[str] = ()) -> str | None:
    excluded = {c.lower() for c in exclude}
    lower_map = {c.lower(): c for c in columns if c.lower() not in excluded}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def detect_schema(
    columns: Sequence[str],
    sample_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, str | None]:
    """Auto-detect text / label / type columns from a tabular schema.

    Falls back to the string column with the longest mean length for text when no known
    name matches. Raises ``ValueError`` when no text or label column can be identified.
    """
    cols = list(columns)
    text_col = _pick_column(cols, _TEXT_COLUMN_CANDIDATES)
    if text_col is None and sample_rows:
        best_len = -1.0
        for col in cols:
            vals = [r.get(col) for r in sample_rows]
            if vals and all(isinstance(v, str) for v in vals if v is not None):
                mean_len = statistics.fmean(len(v or "") for v in vals)
                if mean_len > best_len:
                    best_len, text_col = mean_len, col
    if text_col is None:
        raise ValueError(f"Could not detect a text/dialogue column among columns: {cols}")

    label_col = _pick_column(cols, _LABEL_COLUMN_CANDIDATES, exclude=[text_col])
    if label_col is None:
        raise ValueError(f"Could not detect a label column among columns: {cols}")

    type_col = _pick_column(cols, _TYPE_COLUMN_CANDIDATES, exclude=[text_col, label_col])
    return {"text": text_col, "label": label_col, "type": type_col}


def normalize_rows(
    rows: Iterable[Mapping[str, Any]],
    source: str,
    columns: Sequence[str] | None = None,
    normalize_tags: bool = True,
    start_idx: int = 0,
) -> tuple[list[CorpusRecord], dict[str, int]]:
    """Normalize raw tabular rows into CorpusRecords, dropping empty / unlabeled rows.

    Returns ``(records, stats)`` where stats counts ``raw``, ``dropped_empty`` and
    ``dropped_bad_label`` rows.
    """
    row_list = list(rows)
    cols = list(columns) if columns is not None else (list(row_list[0].keys()) if row_list else [])
    if not cols:
        return [], {"raw": 0, "dropped_empty": 0, "dropped_bad_label": 0}
    schema = detect_schema(cols, row_list[:200])
    text_col, label_col, type_col = schema["text"], schema["label"], schema["type"]

    records: list[CorpusRecord] = []
    dropped_empty = 0
    dropped_bad_label = 0
    for row in row_list:
        raw_text = row.get(text_col)
        text = normalize_dialogue_text(raw_text) if (normalize_tags and raw_text is not None) else " ".join(str(raw_text or "").split())
        if not text:
            dropped_empty += 1
            continue
        label = normalize_label(row.get(label_col))
        if label is None:
            dropped_bad_label += 1
            continue
        raw_type = row.get(type_col) if type_col else None
        rec_type = str(raw_type).strip() if raw_type not in (None, "") else ""
        if not rec_type:
            rec_type = f"{source}_{'scam' if label == 1 else 'benign'}"
        records.append(
            CorpusRecord(
                idx=start_idx + len(records),
                dialogue=text,
                label=label,
                type=rec_type,
                source=source,
                word_count=count_spoken_words(text),
            )
        )
    stats = {"raw": len(row_list), "dropped_empty": dropped_empty, "dropped_bad_label": dropped_bad_label}
    return records, stats


# --------------------------------------------------------------------------------------
# Hugging Face corpora
# --------------------------------------------------------------------------------------


def _load_hf(dataset_name: str) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - datasets is a hard dependency
        raise RuntimeError("The `datasets` package is required to load Hugging Face corpora") from exc
    try:
        return load_dataset(dataset_name)
    except Exception as exc:
        raise RuntimeError(f"Failed to load Hugging Face dataset '{dataset_name}': {exc}") from exc


def load_bothbosu_corpus(
    dataset_name: str = "BothBosu/scam-dialogue",
) -> tuple[list[CorpusRecord], list[CorpusRecord]]:
    """Return ``(train_pool, hf_test)``; the HF test split is kept untouched (no cleaning)."""
    raw = _load_hf(dataset_name)
    if "train" not in raw or "test" not in raw:
        raise ValueError(f"{dataset_name} must expose 'train' and 'test' splits, got {list(raw.keys())}")

    def _convert(split: Any) -> list[CorpusRecord]:
        out: list[CorpusRecord] = []
        for i, row in enumerate(split):
            label = normalize_label(row["label"])
            if label is None:
                raise ValueError(f"{dataset_name}: unexpected label {row['label']!r} at row {i}")
            dialogue = str(row["dialogue"])
            out.append(
                CorpusRecord(
                    idx=i,
                    dialogue=dialogue,
                    label=label,
                    type=str(row.get("type", "") or f"{SOURCE_BOTHBOSU}_{'scam' if label else 'benign'}"),
                    source=SOURCE_BOTHBOSU,
                    word_count=count_spoken_words(dialogue),
                )
            )
        return out

    return _convert(raw["train"]), _convert(raw["test"])


def load_menaattia_corpus(
    dataset_name: str = "menaattia/phone-scam-dataset",
) -> list[CorpusRecord]:
    """Load all published splits of the menaattia corpus as one pool (re-split downstream)."""
    raw = _load_hf(dataset_name)
    records: list[CorpusRecord] = []
    for split_name in sorted(raw.keys()):
        split = raw[split_name]
        recs, _ = normalize_rows(
            (dict(r) for r in split),
            source=SOURCE_MENAATTIA,
            columns=list(split.column_names),
            normalize_tags=True,
            start_idx=len(records),
        )
        records.extend(recs)
    if not records:
        raise ValueError(f"{dataset_name}: no usable rows after normalization")
    return records


# --------------------------------------------------------------------------------------
# Fraud_Call_Detection (GitHub)
# --------------------------------------------------------------------------------------


def parse_fraud_call_text(text: str, source: str = SOURCE_FRAUD_CALL) -> list[CorpusRecord]:
    """Parse ``label<sep>text`` lines (tab, comma, or whitespace separated) or a headed CSV."""
    stripped = text.lstrip("\ufeff")
    lines = stripped.splitlines()
    first = next((ln for ln in lines if ln.strip()), "")

    # Headed CSV/TSV with named columns (e.g. `label,text`).
    header_tokens = {t.strip().strip("\"'").lower() for t in re.split(r"[,\t;]", first)}
    if header_tokens & set(_LABEL_COLUMN_CANDIDATES) and header_tokens & set(_TEXT_COLUMN_CANDIDATES):
        delimiter = "\t" if "\t" in first else (";" if first.count(";") > first.count(",") else ",")
        reader = csv.DictReader(io.StringIO(stripped), delimiter=delimiter)
        recs, _ = normalize_rows(list(reader), source=source, columns=reader.fieldnames or [], normalize_tags=False)
        return recs

    records: list[CorpusRecord] = []
    for line in lines:
        if not line.strip():
            continue
        m = _FRAUD_LINE_RE.match(line)
        if not m:
            continue
        label = normalize_label(m.group("label"))
        body = m.group("text").strip()
        if len(body) >= 2 and body[0] == body[-1] == '"':
            body = body[1:-1].replace('""', '"')
        body = " ".join(unicodedata.normalize("NFKC", body).split())
        if label is None or not body:
            continue
        records.append(
            CorpusRecord(
                idx=len(records),
                dialogue=body,
                label=label,
                type=f"{source}_{'scam' if label == 1 else 'benign'}",
                source=source,
                word_count=count_spoken_words(body),
            )
        )
    return records


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "scam-mil-data-loader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _candidate_fraud_call_urls() -> list[str]:
    urls = [
        f"https://raw.githubusercontent.com/{FRAUD_CALL_REPO}/{branch}/{name}"
        for branch in _FRAUD_CALL_BRANCHES
        for name in FRAUD_CALL_KNOWN_FILES
    ]
    # Discover any other data-like file through the GitHub contents API.
    try:
        listing = json.loads(_http_get(f"https://api.github.com/repos/{FRAUD_CALL_REPO}/contents", timeout=15.0))
        for entry in listing:
            name = str(entry.get("name", ""))
            url = entry.get("download_url")
            if url and name not in FRAUD_CALL_KNOWN_FILES and name.lower().endswith((".txt", ".csv", ".tsv", ".file")):
                urls.append(str(url))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass
    return urls


def load_fraud_call_corpus(
    cache_dir: Path = Path("data/external/fraud_call"),
    local_path: Path | str | None = None,
) -> list[CorpusRecord]:
    """Load the Fraud_Call_Detection corpus from a local file, the cache, or GitHub.

    Resolution order: ``local_path`` (offline/tests) -> any known file already in
    ``cache_dir`` -> download from GitHub raw URLs (saved into ``cache_dir``).
    """
    if local_path is not None:
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Fraud_Call local file not found: {path}")
        records = parse_fraud_call_text(path.read_text(encoding="utf-8", errors="replace"))
        if not records:
            raise ValueError(f"No fraud/normal rows parsed from {path}")
        return records

    cache = Path(cache_dir)
    for name in FRAUD_CALL_KNOWN_FILES:
        cached = cache / name
        if cached.exists() and cached.stat().st_size > 0:
            records = parse_fraud_call_text(cached.read_text(encoding="utf-8", errors="replace"))
            if records:
                return records

    errors: list[str] = []
    for url in _candidate_fraud_call_urls():
        try:
            payload = _http_get(url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")
            continue
        text = payload.decode("utf-8", errors="replace")
        records = parse_fraud_call_text(text)
        if records:
            cache.mkdir(parents=True, exist_ok=True)
            filename = url.rsplit("/", 1)[-1]
            if filename not in FRAUD_CALL_KNOWN_FILES:
                filename = FRAUD_CALL_KNOWN_FILES[0]
            (cache / filename).write_text(text, encoding="utf-8")
            return records
        errors.append(f"{url}: no parseable fraud/normal rows")

    raise RuntimeError(
        "Could not obtain the Fraud_Call_Detection corpus. Place the data file "
        f"(one of {FRAUD_CALL_KNOWN_FILES}) in '{cache}' or pass local_path. Attempts:\n  "
        + "\n  ".join(errors[:12])
    )


# --------------------------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------------------------


def _percentile(sorted_vals: Sequence[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _eda_key(text: str) -> str:
    # Local import keeps corpora.py free of a circular import with multi_corpus.py.
    from scam_mil.data.multi_corpus import normalize_for_dedup

    return normalize_for_dedup(text)


def compute_corpus_eda(records: Sequence[CorpusRecord]) -> dict[str, Any]:
    """Corpus statistics: size, class balance, length distribution, duplicates and conflicts."""
    total = len(records)
    pos = sum(1 for r in records if r.label == 1)
    neg = total - pos
    word_counts = sorted(r.word_count if r.word_count > 0 else count_spoken_words(r.dialogue) for r in records)

    labels_by_key: dict[str, set[int]] = defaultdict(set)
    count_by_key: dict[str, int] = defaultdict(int)
    for r in records:
        key = _eda_key(r.dialogue)
        labels_by_key[key].add(r.label)
        count_by_key[key] += 1
    exact_dups = sum(c - 1 for c in count_by_key.values() if c > 1)
    conflict_keys = [k for k, labels in labels_by_key.items() if len(labels) > 1]
    conflict_rows = sum(count_by_key[k] for k in conflict_keys)

    by_source: dict[str, int] = defaultdict(int)
    by_type: dict[str, int] = defaultdict(int)
    for r in records:
        by_source[r.source] += 1
        by_type[r.type] += 1

    return {
        "total": total,
        "num_pos": pos,
        "num_neg": neg,
        "pos_ratio": (pos / total) if total else 0.0,
        "word_count": {
            "mean": float(statistics.fmean(word_counts)) if word_counts else 0.0,
            "median": float(statistics.median(word_counts)) if word_counts else 0.0,
            "p10": _percentile(word_counts, 0.10),
            "p90": _percentile(word_counts, 0.90),
            "min": int(word_counts[0]) if word_counts else 0,
            "max": int(word_counts[-1]) if word_counts else 0,
        },
        "exact_duplicates": int(exact_dups),
        "unique_texts": len(count_by_key),
        "cross_label_conflicts": len(conflict_keys),
        "cross_label_conflict_rows": int(conflict_rows),
        "by_source": dict(sorted(by_source.items())),
        "by_type": dict(sorted(by_type.items())),
    }
