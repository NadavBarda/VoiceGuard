"""Leak-free frozen multi-corpus splits, domain-balanced MIL dataset/sampler, and trainer.

Pipeline (Weeks 9-10):

1. Load each corpus into :class:`~scam_mil.data.corpora.CorpusRecord` pools.
2. Clean degenerate rows, drop cross-label contradictions and exact duplicates
   (intra- and cross-corpus) so train/val/test are disjoint across *all* corpora.
3. Keep the ``BothBosu`` HF ``test`` split untouched; split external corpora 70/15/15
   (stratified, deterministic). Persist everything as a JSON manifest.
4. Train with :class:`MultiCorpusMILDataset` + :func:`build_domain_balanced_sampler`.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field, model_validator
from torch.utils.data import Dataset, WeightedRandomSampler

from scam_mil.data.asr_noise import apply_asr_noise
from scam_mil.data.corpora import (
    SOURCE_BOTHBOSU,
    SOURCE_FRAUD_CALL,
    SOURCE_MENAATTIA,
    CorpusRecord,
    count_spoken_words,
)
from scam_mil.data.preprocessing import Turn, format_turns, parse_turns
from scam_mil.data.stitching import (
    create_stitched_benign_control,
    create_stitched_scam_dialogue,
)
from scam_mil.data.windowing import Window, slice_windows

_SPEAKER_TAG_TOKEN_RE = re.compile(r"(?i)\b(caller|receiver)\s*:")
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})
_NON_WORD_RE = re.compile(r"[^\w\s]")


class MultiCorpusConfig(BaseModel):
    sources: list[str] = Field(
        default_factory=lambda: [SOURCE_BOTHBOSU, SOURCE_MENAATTIA, SOURCE_FRAUD_CALL]
    )
    host_sources: list[str] = Field(default_factory=lambda: [SOURCE_BOTHBOSU, SOURCE_MENAATTIA])
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    bothbosu_val_ratio: float = Field(default=0.15, gt=0.0, lt=0.5)
    min_spoken_words: int = Field(default=5, ge=1)
    deduplicate: bool = True
    remove_label_conflicts: bool = True
    short_call_word_threshold: int = Field(default=50, ge=1)
    short_call_stitch_prob: float = Field(default=0.40, ge=0.0, le=1.0)
    benign_control_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    balance_domains: bool = True
    asr_noise_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    asr_wer_min: float = Field(default=0.05, ge=0.0, le=0.5)
    asr_wer_max: float = Field(default=0.20, ge=0.0, le=0.5)
    epochs: int = Field(default=6, ge=1)
    seed: int = 42
    val_needle_pos: int = Field(default=100, ge=1)
    val_needle_neg: int = Field(default=100, ge=1)
    samples_per_epoch: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate(self) -> MultiCorpusConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"train/val/test ratios must sum to 1.0, got {total:.4f}")
        if self.asr_wer_max < self.asr_wer_min:
            raise ValueError("asr_wer_max must be >= asr_wer_min")
        if not self.sources:
            raise ValueError("sources must not be empty")
        return self


@dataclass
class MultiCorpusSplits:
    train: list[CorpusRecord]
    val: list[CorpusRecord]
    test: list[CorpusRecord]
    data_audit: dict[str, Any] = field(default_factory=dict)

    def by_source(self, split: str) -> dict[str, list[CorpusRecord]]:
        records: list[CorpusRecord] = getattr(self, split)
        grouped: dict[str, list[CorpusRecord]] = defaultdict(list)
        for r in records:
            grouped[r.source].append(r)
        return dict(grouped)

    @property
    def sources(self) -> list[str]:
        return sorted({r.source for r in (*self.train, *self.val, *self.test)})


# --------------------------------------------------------------------------------------
# Dedup / cleaning / splitting
# --------------------------------------------------------------------------------------


def normalize_for_dedup(text: str, *, strip_speaker_tags: bool = True) -> str:
    """Lowercase, strip punctuation, collapse whitespace (and drop speaker tags by default)."""
    out = unicodedata.normalize("NFKC", str(text)).casefold()
    if strip_speaker_tags:
        out = _SPEAKER_TAG_TOKEN_RE.sub(" ", out)
    out = out.translate(_PUNCT_TABLE)
    out = _NON_WORD_RE.sub(" ", out)
    return " ".join(out.split())


def _with_word_count(rec: CorpusRecord) -> CorpusRecord:
    if rec.word_count > 0:
        return rec
    return CorpusRecord(
        idx=rec.idx,
        dialogue=rec.dialogue,
        label=rec.label,
        type=rec.type,
        source=rec.source,
        word_count=count_spoken_words(rec.dialogue),
    )


def _stratified_group_split(
    groups: list[list[CorpusRecord]],
    fractions: Sequence[float],
    seed: int,
    stratify_key: str = "label",
) -> list[list[CorpusRecord]]:
    """Deterministic stratified split of record groups (a group never straddles splits)."""
    rng = random.Random(seed)
    by_stratum: dict[Any, list[list[CorpusRecord]]] = defaultdict(list)
    for g in groups:
        by_stratum[getattr(g[0], stratify_key)].append(g)

    outputs: list[list[CorpusRecord]] = [[] for _ in fractions]
    for stratum in sorted(by_stratum, key=str):
        items = sorted(by_stratum[stratum], key=lambda g: (g[0].idx, g[0].dialogue))
        rng.shuffle(items)
        n = len(items)
        # Largest-remainder allocation; the first split absorbs leftovers.
        raw = [f * n for f in fractions]
        counts = [math.floor(x) for x in raw]
        remainder = n - sum(counts)
        order = sorted(range(len(fractions)), key=lambda i: raw[i] - counts[i], reverse=True)
        for i in order[:remainder]:
            counts[i] += 1
        cursor = 0
        for i, c in enumerate(counts):
            for g in items[cursor : cursor + c]:
                outputs[i].extend(g)
            cursor += c
    for out in outputs:
        out.sort(key=lambda r: (r.source, r.idx))
    return outputs


def build_frozen_multi_corpus_splits(
    cfg: MultiCorpusConfig | None = None,
    corpora: Mapping[str, Sequence[CorpusRecord]] | None = None,
    bothbosu_test: Sequence[CorpusRecord] | None = None,
    fraud_call_cache_dir: Path | str = Path("data/external/fraud_call"),
) -> MultiCorpusSplits:
    """Build leak-free, deterministic train/val/test splits across every configured corpus.

    ``corpora`` maps source name -> pool. For ``bothbosu`` the pool is the HF ``train``
    split, and ``bothbosu_test`` is the untouched HF ``test`` split (frozen final holdout).
    When ``corpora`` is None the configured sources are loaded from the network.
    """
    cfg = cfg or MultiCorpusConfig()
    if corpora is None:
        corpora, loaded_test = load_configured_corpora(cfg, fraud_call_cache_dir=fraud_call_cache_dir)
        bothbosu_test = loaded_test if bothbosu_test is None else bothbosu_test

    missing = [s for s in cfg.sources if s not in corpora]
    if missing:
        raise ValueError(f"Configured sources missing from corpora: {missing}")

    frozen_test = [_with_word_count(r) for r in (bothbosu_test or [])]
    pools = {s: [_with_word_count(r) for r in corpora[s]] for s in cfg.sources}

    audit: dict[str, Any] = {"config": cfg.model_dump(mode="json"), "per_source": {}}
    stats: dict[str, dict[str, int]] = {
        s: {
            "raw": len(pools[s]),
            "dropped_short": 0,
            "dropped_conflict": 0,
            "dropped_dup": 0,
            "dropped_dup_intra": 0,
            "dropped_dup_cross": 0,
            "dropped_test_leak": 0,
        }
        for s in cfg.sources
    }

    # 1) Degenerate rows.
    cleaned: dict[str, list[tuple[str, CorpusRecord]]] = {}
    for s in cfg.sources:
        kept: list[tuple[str, CorpusRecord]] = []
        for r in pools[s]:
            if r.word_count < cfg.min_spoken_words:
                stats[s]["dropped_short"] += 1
                continue
            kept.append((normalize_for_dedup(r.dialogue), r))
        cleaned[s] = kept

    # 2) Cross-label contradictions (computed over every corpus + frozen test).
    frozen_keys = {normalize_for_dedup(r.dialogue): r.label for r in frozen_test}
    labels_by_key: dict[str, set[int]] = defaultdict(set)
    for r in frozen_test:
        labels_by_key[normalize_for_dedup(r.dialogue)].add(r.label)
    for s in cfg.sources:
        for key, r in cleaned[s]:
            labels_by_key[key].add(r.label)
    conflict_keys = {k for k, v in labels_by_key.items() if len(v) > 1}
    audit["num_conflict_keys"] = len(conflict_keys)
    audit["frozen_test_conflict_keys"] = sum(1 for k in frozen_keys if k in conflict_keys)
    if cfg.remove_label_conflicts:
        for s in cfg.sources:
            kept = []
            for key, r in cleaned[s]:
                if key in conflict_keys:
                    stats[s]["dropped_conflict"] += 1
                else:
                    kept.append((key, r))
            cleaned[s] = kept

    # 3) Frozen-test leakage is ALWAYS removed; exact duplicates removed when configured.
    #    Without dedup, duplicates are grouped so a text never straddles splits.
    owner: dict[str, str] = {k: "__frozen_test__" for k in frozen_keys}
    groups_by_source: dict[str, list[list[CorpusRecord]]] = {}
    for s in cfg.sources:
        local: dict[str, list[CorpusRecord]] = {}
        order: list[str] = []
        for key, r in cleaned[s]:
            prev_owner = owner.get(key)
            if prev_owner == "__frozen_test__":
                stats[s]["dropped_test_leak"] += 1
                stats[s]["dropped_dup"] += 1
                continue
            if prev_owner is not None and prev_owner != s:
                # Cross-corpus duplicate: first configured source keeps it.
                stats[s]["dropped_dup"] += 1
                stats[s]["dropped_dup_cross"] += 1
                continue
            if key in local:
                if cfg.deduplicate:
                    stats[s]["dropped_dup"] += 1
                    stats[s]["dropped_dup_intra"] += 1
                else:
                    local[key].append(r)
                continue
            owner[key] = s
            local[key] = [r]
            order.append(key)
        groups_by_source[s] = [local[k] for k in order]

    # 4) Splits.
    train: list[CorpusRecord] = []
    val: list[CorpusRecord] = []
    test: list[CorpusRecord] = list(frozen_test)
    for s_i, s in enumerate(cfg.sources):
        groups = groups_by_source[s]
        seed = cfg.seed + 1009 * (s_i + 1)
        if s == SOURCE_BOTHBOSU:
            tr_frac = 1.0 - cfg.bothbosu_val_ratio
            s_train, s_val = _stratified_group_split(groups, [tr_frac, cfg.bothbosu_val_ratio], seed, "type")
            s_test: list[CorpusRecord] = []
        else:
            s_train, s_val, s_test = _stratified_group_split(
                groups, [cfg.train_ratio, cfg.val_ratio, cfg.test_ratio], seed, "label"
            )
        train.extend(s_train)
        val.extend(s_val)
        test.extend(s_test)
        kept_n = len(s_train) + len(s_val) + len(s_test)
        stats[s]["kept"] = kept_n
        stats[s]["train"] = len(s_train)
        stats[s]["val"] = len(s_val)
        stats[s]["test"] = len(s_test) if s != SOURCE_BOTHBOSU else len(frozen_test)
        stats[s]["train_pos"] = sum(r.label for r in s_train)
        stats[s]["val_pos"] = sum(r.label for r in s_val)
        stats[s]["test_pos"] = (
            sum(r.label for r in s_test) if s != SOURCE_BOTHBOSU else sum(r.label for r in frozen_test)
        )

    audit["per_source"] = stats
    audit["frozen_bothbosu_test"] = len(frozen_test)
    audit["totals"] = {"train": len(train), "val": len(val), "test": len(test)}
    splits = MultiCorpusSplits(train=train, val=val, test=test, data_audit=audit)
    overlap = check_split_disjointness(splits)
    audit["disjointness"] = overlap
    if any(overlap.values()):
        raise RuntimeError(f"Split leakage detected after dedup: {overlap}")
    audit["fingerprint"] = splits_fingerprint(splits)
    return splits


def check_split_disjointness(splits: MultiCorpusSplits) -> dict[str, int]:
    """Count normalized-text overlaps between every pair of splits (all corpora pooled)."""
    keys = {
        name: {normalize_for_dedup(r.dialogue) for r in getattr(splits, name)}
        for name in ("train", "val", "test")
    }
    return {
        "train_val": len(keys["train"] & keys["val"]),
        "train_test": len(keys["train"] & keys["test"]),
        "val_test": len(keys["val"] & keys["test"]),
    }


def splits_fingerprint(splits: MultiCorpusSplits) -> str:
    h = hashlib.sha256()
    for name in ("train", "val", "test"):
        for r in getattr(splits, name):
            h.update(f"{name}|{r.source}|{r.idx}|{r.label}|{r.dialogue}\n".encode())
    return h.hexdigest()


def load_configured_corpora(
    cfg: MultiCorpusConfig,
    fraud_call_cache_dir: Path | str = Path("data/external/fraud_call"),
) -> tuple[dict[str, list[CorpusRecord]], list[CorpusRecord]]:
    """Load every configured corpus from the network (or the Fraud_Call cache)."""
    from scam_mil.data.corpora import (
        load_bothbosu_corpus,
        load_fraud_call_corpus,
        load_menaattia_corpus,
    )

    corpora: dict[str, list[CorpusRecord]] = {}
    frozen_test: list[CorpusRecord] = []
    for s in cfg.sources:
        if s == SOURCE_BOTHBOSU:
            corpora[s], frozen_test = load_bothbosu_corpus()
        elif s == SOURCE_MENAATTIA:
            corpora[s] = load_menaattia_corpus()
        elif s == SOURCE_FRAUD_CALL:
            corpora[s] = load_fraud_call_corpus(cache_dir=Path(fraud_call_cache_dir))
        else:
            raise ValueError(f"Unknown corpus source '{s}'")
    return corpora, frozen_test


def save_split_manifest(splits: MultiCorpusSplits, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "fingerprint": splits_fingerprint(splits),
        "data_audit": splits.data_audit,
        "splits": {name: [r.to_dict() for r in getattr(splits, name)] for name in ("train", "val", "test")},
    }
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def load_split_manifest(path: str | Path) -> MultiCorpusSplits:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_splits = payload.get("splits", {})
    splits = MultiCorpusSplits(
        train=[CorpusRecord.from_dict(r) for r in raw_splits.get("train", [])],
        val=[CorpusRecord.from_dict(r) for r in raw_splits.get("val", [])],
        test=[CorpusRecord.from_dict(r) for r in raw_splits.get("test", [])],
        data_audit=dict(payload.get("data_audit", {})),
    )
    expected = payload.get("fingerprint")
    if expected and expected != splits_fingerprint(splits):
        raise ValueError(f"Split manifest fingerprint mismatch for {path}: file was modified")
    return splits


# --------------------------------------------------------------------------------------
# Dataset & sampler
# --------------------------------------------------------------------------------------


def as_caller_turns(turns: Sequence[Turn]) -> list[Turn]:
    """Tag un-diarized turns as `caller` so spliced short calls carry no missing-tag shortcut."""
    return [Turn(speaker=t.speaker or "caller", text=t.text, words=t.words) for t in turns]


class MultiCorpusMILDataset(Dataset):
    """MIL bag dataset over mixed corpora with short-call stitching and matched controls.

    * Short scams (``word_count < short_call_word_threshold``) are spliced into a
      multi-turn benign host from ``host_sources`` with ``short_call_stitch_prob``.
    * Short benign calls are spliced the same way with ``benign_control_prob`` so the
      seam itself carries no label signal (matched benign-in-benign controls).
    * Long records follow the base ``AppConfig.data`` stitching probabilities.
    * Optional ASR noise samples a per-item WER uniformly in ``[asr_wer_min, asr_wer_max]``.
    """

    def __init__(
        self,
        records: Sequence[CorpusRecord],
        app_cfg: Any,
        multi_cfg: MultiCorpusConfig,
        is_train: bool = True,
        force_drop_tags: bool = False,
        seed: int | None = None,
    ) -> None:
        self.records = [_with_word_count(r) for r in records]
        self.app_cfg = app_cfg
        self.multi_cfg = multi_cfg
        self.is_train = is_train
        self.force_drop_tags = force_drop_tags
        self.rng = random.Random(multi_cfg.seed if seed is None else seed)
        self._parsed_turns: list[list[Turn]] = [parse_turns(r.dialogue) for r in self.records]

        thr = multi_cfg.short_call_word_threshold
        self._benign_indices = [i for i, r in enumerate(self.records) if r.label == 0]
        hosts = [
            i
            for i in self._benign_indices
            if self.records[i].source in multi_cfg.host_sources and len(self._parsed_turns[i]) >= 2
        ]
        if not hosts:
            hosts = [i for i in self._benign_indices if self.records[i].word_count >= thr]
        self._host_indices = hosts or list(self._benign_indices)

    def __len__(self) -> int:
        return len(self.records)

    def is_short(self, idx: int) -> bool:
        return self.records[idx].word_count < self.multi_cfg.short_call_word_threshold

    def _pick_host(self, exclude: int) -> int | None:
        pool = [h for h in self._host_indices if h != exclude]
        return self.rng.choice(pool) if pool else None

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        turns = self._parsed_turns[idx]
        data_cfg = self.app_cfg.data
        label = rec.label
        sample_type = rec.type
        is_stitched = False
        short = self.is_short(idx)

        if self.is_train and self._benign_indices:
            if label == 1:
                prob = self.multi_cfg.short_call_stitch_prob if short else data_cfg.stitch_train_prob
                if prob > 0.0 and self.rng.random() < prob:
                    host_idx = self._pick_host(idx)
                    if host_idx is not None:
                        stitched = create_stitched_scam_dialogue(
                            benign_turns=self._parsed_turns[host_idx],
                            scam_turns=as_caller_turns(turns),
                            rng=self.rng,
                            benign_type=self.records[host_idx].type,
                            scam_type=rec.type,
                            needle_min_words=data_cfg.needle_min_words,
                            needle_max_words=data_cfg.needle_max_words,
                            speaker_mode=data_cfg.speaker_mode,
                        )
                        turns, sample_type, is_stitched = list(stitched.turns), stitched.source_type, True
            else:
                if short:
                    # Matched control: the short benign call becomes the spliced block.
                    prob = self.multi_cfg.benign_control_prob
                    if prob > 0.0 and self.rng.random() < prob:
                        host_idx = self._pick_host(idx)
                        if host_idx is not None:
                            stitched = create_stitched_benign_control(
                                benign_a_turns=self._parsed_turns[host_idx],
                                benign_b_turns=as_caller_turns(turns),
                                rng=self.rng,
                                type_a=self.records[host_idx].type,
                                type_b=rec.type,
                                needle_min_words=data_cfg.needle_min_words,
                                needle_max_words=data_cfg.needle_max_words,
                                speaker_mode=data_cfg.speaker_mode,
                            )
                            turns, sample_type, is_stitched = list(stitched.turns), stitched.source_type, True
                elif data_cfg.stitch_benign_control_prob > 0.0 and self.rng.random() < data_cfg.stitch_benign_control_prob:
                    diff = [b for b in self._benign_indices if b != idx and self.records[b].type != rec.type]
                    donors = diff or [b for b in self._benign_indices if b != idx]
                    if donors:
                        donor_idx = self.rng.choice(donors)
                        stitched = create_stitched_benign_control(
                            benign_a_turns=turns,
                            benign_b_turns=as_caller_turns(self._parsed_turns[donor_idx]),
                            rng=self.rng,
                            type_a=rec.type,
                            type_b=self.records[donor_idx].type,
                            needle_min_words=data_cfg.needle_min_words,
                            needle_max_words=data_cfg.needle_max_words,
                            speaker_mode=data_cfg.speaker_mode,
                        )
                        turns, sample_type, is_stitched = list(stitched.turns), stitched.source_type, True

        drop_tags = self.force_drop_tags
        if not drop_tags and self.is_train and data_cfg.speaker_tag_dropout > 0.0:
            drop_tags = self.rng.random() < data_cfg.speaker_tag_dropout

        formatted = format_turns(turns, speaker_mode=data_cfg.speaker_mode, drop_tags=drop_tags)
        wer_used = 0.0
        apply_noise = self.is_train and self.multi_cfg.asr_noise_prob > 0.0
        if apply_noise and self.rng.random() < self.multi_cfg.asr_noise_prob:
            wer_used = self.rng.uniform(self.multi_cfg.asr_wer_min, self.multi_cfg.asr_wer_max)
            noisy_text = apply_asr_noise(
                formatted.rendered_text,
                lowercase=True,
                strip_punctuation=True,
                wer=wer_used,
                preserve_speaker_tags=False,
                rng=self.rng,
            )
            formatted = format_turns(parse_turns(noisy_text), speaker_mode="strip", drop_tags=True)

        win_cfg = self.app_cfg.windowing
        windows = slice_windows(
            formatted,
            window_size=win_cfg.window_size,
            stride=win_cfg.effective_stride,
            right_align_tail=win_cfg.right_align_tail,
            min_window_words=win_cfg.min_window_words,
            jitter_ratio=win_cfg.train_jitter_ratio if self.is_train else 0.0,
            rng=self.rng if self.is_train else None,
        )
        if not windows:
            windows = [Window(0, rec.dialogue, 0, 1, 0, len(rec.dialogue))]

        return {
            "idx": idx,
            "source_idx": rec.idx,
            "source": rec.source,
            "label": label,
            "type": sample_type,
            "is_stitched": is_stitched,
            "is_short": short,
            "asr_wer": wer_used,
            "windows": windows,
            "window_texts": [w.text for w in windows],
            "formatted": formatted,
        }


def domain_balanced_weights(records: Sequence[CorpusRecord]) -> list[float]:
    """Per-record weights: equal mass per source, split 50/50 between labels within a source."""
    counts = Counter((r.source, r.label) for r in records)
    sources = sorted({r.source for r in records})
    labels_per_source = {s: sorted({lab for (src, lab) in counts if src == s}) for s in sources}
    n_sources = max(1, len(sources))
    weights: list[float] = []
    for r in records:
        n_labels = len(labels_per_source[r.source])
        weights.append(1.0 / n_sources / n_labels / counts[(r.source, r.label)])
    return weights


def build_domain_balanced_sampler(
    records: Sequence[CorpusRecord],
    seed: int = 42,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    if not records:
        raise ValueError("Cannot build a sampler over an empty record list")
    weights = domain_balanced_weights(records)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=int(num_samples or len(records)),
        replacement=True,
        generator=gen,
    )


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _nanmean(values: Sequence[float]) -> float:
    finite = [v for v in values if v is not None and not math.isnan(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def train_multi_corpus_model(
    app_cfg: Any,
    multi_cfg: MultiCorpusConfig,
    splits: MultiCorpusSplits,
    output_dir: str | Path,
    init_checkpoint: str | Path | None = None,
    console: Any | None = None,
) -> dict[str, Any]:
    """Domain-balanced multi-corpus MIL training (optionally fine-tuning `init_checkpoint`).

    Model selection: ``0.5 * macro(val bag PR-AUC across corpora) + 0.5 * BothBosu val
    needle window ROC-AUC``.
    """
    from rich.console import Console
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    from scam_mil.config import save_config
    from scam_mil.data.dataset import MILBagCollator
    from scam_mil.data.stitching import build_needle_benchmark
    from scam_mil.evaluation.metrics import (
        calibrate_threshold,
        compute_tier1_bag_metrics,
        compute_tier2_needle_metrics,
    )
    from scam_mil.model.losses import MILCompositeLoss
    from scam_mil.model.mil_model import MILScamDetector, WindowScamClassifier
    from scam_mil.training.trainer import (
        _build_optimizer,
        _predict_records_mil,
        _predict_stitched_mil,
        _resolve_device_and_amp,
        set_seed,
    )

    out_console = console or Console()
    set_seed(multi_cfg.seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(app_cfg, out_dir / "config.yaml")
    (out_dir / "multi_corpus_config.json").write_text(multi_cfg.model_dump_json(indent=2), encoding="utf-8")
    save_split_manifest(splits, out_dir / "split_manifest.json")

    device, amp_dtype, use_grad_scaler = _resolve_device_and_amp(app_cfg.training.precision)
    model = MILScamDetector.from_config(app_cfg.model)
    tokenizer = None
    if init_checkpoint is not None:
        init_wc, init_tok, _ = WindowScamClassifier.load_pretrained(init_checkpoint, map_location="cpu")
        model.window_classifier.load_state_dict(init_wc.state_dict())
        tokenizer = init_tok
        del init_wc
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(app_cfg.model.backbone)
    model = model.to(device)
    criterion = MILCompositeLoss(
        neg_instance_weight=app_cfg.loss.neg_instance_weight,
        pos_sparsity_weight=app_cfg.loss.pos_sparsity_weight,
    )

    val_by_source = splits.by_source("val")
    bothbosu_val = val_by_source.get(SOURCE_BOTHBOSU, [])
    val_needle = build_needle_benchmark(
        bothbosu_val,
        num_pos=multi_cfg.val_needle_pos,
        num_neg=multi_cfg.val_needle_neg,
        seed=multi_cfg.seed + 101,
        speaker_mode=app_cfg.data.speaker_mode,
        needle_min_words=app_cfg.data.needle_min_words,
        needle_max_words=app_cfg.data.needle_max_words,
    )
    out_console.print(
        f"[bold cyan]Multi-corpus MIL training[/bold cyan] | device={device} | init={init_checkpoint or 'backbone'} | "
        f"train={len(splits.train)} val={len(splits.val)} test={len(splits.test)} | "
        f"sources={sorted(val_by_source)} | val_needle={len(val_needle)}"
    )

    train_ds = MultiCorpusMILDataset(splits.train, app_cfg, multi_cfg, is_train=True, seed=multi_cfg.seed)
    collator = MILBagCollator(tokenizer=tokenizer, max_token_length=app_cfg.windowing.max_token_length)
    if multi_cfg.balance_domains:
        sampler = build_domain_balanced_sampler(
            splits.train, seed=multi_cfg.seed, num_samples=multi_cfg.samples_per_epoch
        )
        train_loader = DataLoader(
            train_ds, batch_size=app_cfg.training.batch_size_bags, sampler=sampler,
            num_workers=app_cfg.training.num_workers, collate_fn=collator,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=app_cfg.training.batch_size_bags, shuffle=True,
            num_workers=app_cfg.training.num_workers, collate_fn=collator,
        )

    optimizer = _build_optimizer(model, app_cfg)
    steps_per_epoch = math.ceil(len(train_loader) / app_cfg.training.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * multi_cfg.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * app_cfg.training.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    metrics_jsonl = out_dir / "metrics.jsonl"
    best_dir = out_dir / "best_window_model"

    best_score, best_epoch, patience = -1.0, 0, 0
    best_summary: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, multi_cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_total = run_bag = 0.0
        n_batches = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, bag_lengths=batch["bag_lengths"])
                    loss_out = criterion(out.bag_logits, out.per_bag_logits, labels)
            else:
                out = model(input_ids=input_ids, attention_mask=attention_mask, bag_lengths=batch["bag_lengths"])
                loss_out = criterion(out.bag_logits, out.per_bag_logits, labels)
            if not torch.isfinite(loss_out.total):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {step_idx}")
            scaled = loss_out.total / app_cfg.training.grad_accum_steps
            if use_grad_scaler:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            run_total += float(loss_out.total.item())
            run_bag += float(loss_out.bag_bce.item())
            n_batches += 1
            if step_idx % app_cfg.training.grad_accum_steps == 0 or step_idx == len(train_loader):
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), app_cfg.training.max_grad_norm)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                writer.add_scalar("train/step_loss", float(loss_out.total.item()), global_step)

        # ---- validation ----
        all_val_preds = []
        preds_by_source: dict[str, list[Any]] = {}
        per_corpus: dict[str, dict[str, float]] = {}
        for source in sorted(val_by_source):
            recs = [r.to_dialogue_record() for r in val_by_source[source]]
            preds = _predict_records_mil(model, tokenizer, recs, app_cfg, device, amp_dtype)
            all_val_preds.extend(preds)
            preds_by_source[source] = preds
            t1 = compute_tier1_bag_metrics(preds, threshold=0.5)
            per_corpus[source] = {"pr_auc": t1["pr_auc"], "roc_auc": t1["roc_auc"], "n": len(preds)}
        cal = calibrate_threshold([p.label for p in all_val_preds], [p.max_prob for p in all_val_preds])
        per_corpus_thr = {
            source: calibrate_threshold([p.label for p in preds], [p.max_prob for p in preds])["best_f1_threshold"]
            for source, preds in preds_by_source.items()
        }

        needle_auc = float("nan")
        needle_metrics: dict[str, Any] = {}
        if val_needle:
            needle_preds = _predict_stitched_mil(model, tokenizer, val_needle, app_cfg, device, amp_dtype)
            needle_metrics = compute_tier2_needle_metrics(needle_preds, threshold=cal["best_f1_threshold"])
            needle_auc = needle_metrics["window_roc_auc"]

        macro_pr = _nanmean([m["pr_auc"] for m in per_corpus.values()])
        if math.isnan(needle_auc):
            composite = macro_pr
        elif math.isnan(macro_pr):
            composite = needle_auc
        else:
            composite = 0.5 * macro_pr + 0.5 * needle_auc
        if math.isnan(composite):
            composite = 0.0

        rec_epoch = {
            "epoch": epoch,
            "epoch_sec": round(time.perf_counter() - t0, 2),
            "train_loss": round(run_total / max(1, n_batches), 5),
            "train_bag_bce": round(run_bag / max(1, n_batches), 5),
            "val_macro_bag_pr_auc": round(macro_pr, 5),
            "val_per_corpus": per_corpus,
            "val_bothbosu_needle_window_roc_auc": round(needle_auc, 5),
            "val_needle_top1_hit": needle_metrics.get("top1_hit_rate"),
            "composite_score": round(composite, 5),
            "calibrated_thresholds": cal,
            "per_corpus_thresholds": per_corpus_thr,
        }
        history.append(rec_epoch)
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_epoch) + "\n")
        writer.add_scalar("epoch/composite_score", composite, epoch)
        writer.add_scalar("epoch/val_macro_bag_pr_auc", macro_pr, epoch)
        writer.add_scalar("epoch/val_needle_window_roc_auc", needle_auc, epoch)
        for source, m in per_corpus.items():
            writer.add_scalar(f"epoch/val_pr_auc_{source}", m["pr_auc"], epoch)

        improved = composite > best_score + 1e-5
        if improved:
            best_score, best_epoch, best_summary, patience = composite, epoch, rec_epoch, 0
            metadata = {
                "backbone": app_cfg.model.backbone,
                "pooling": app_cfg.model.pooling,
                "window_size": app_cfg.windowing.window_size,
                "stride": app_cfg.windowing.effective_stride,
                "min_window_words": app_cfg.windowing.min_window_words,
                "max_token_length": app_cfg.windowing.max_token_length,
                "speaker_mode": app_cfg.data.speaker_mode,
                "best_epoch": best_epoch,
                "best_composite_score": round(best_score, 5),
                "best_f1_threshold": cal["best_f1_threshold"],
                "youden_threshold": cal["youden_threshold"],
                "high_threshold": cal["high_threshold"],
                "low_threshold": cal["low_threshold"],
                "per_corpus_thresholds": per_corpus_thr,
                "consecutive_windows": app_cfg.inference.consecutive_windows,
                "cooldown_windows": app_cfg.inference.cooldown_windows,
                "training_regime": "multi_corpus",
                "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
                "sources": sorted(val_by_source),
                "split_fingerprint": splits.data_audit.get("fingerprint") or splits_fingerprint(splits),
            }
            model.window_classifier.save_pretrained(best_dir, tokenizer=tokenizer, metadata=metadata, save_dtype=amp_dtype)
            save_config(app_cfg, best_dir / "train_config.yaml")
            (best_dir / "multi_corpus_config.json").write_text(multi_cfg.model_dump_json(indent=2), encoding="utf-8")
        else:
            patience += 1

        per_str = " ".join(f"{s}={m['pr_auc']:.4f}" for s, m in per_corpus.items())
        marker = " [bold green]*BEST*[/bold green]" if improved else ""
        out_console.print(
            f"Epoch {epoch}/{multi_cfg.epochs} ({rec_epoch['epoch_sec']:.1f}s) | loss={rec_epoch['train_loss']:.4f} | "
            f"val_PR({per_str}) macro={macro_pr:.4f} | bothbosu_needle_winAUC={needle_auc:.4f} | "
            f"composite={composite:.4f}{marker}"
        )
        if patience >= app_cfg.training.early_stopping_patience:
            out_console.print(f"[yellow]Early stopping after epoch {epoch} (best={best_epoch}).[/yellow]")
            break

    writer.close()
    result = {
        "output_dir": str(out_dir),
        "best_checkpoint": str(best_dir),
        "best_epoch": best_epoch,
        "best_composite_score": best_score,
        "best_metrics": best_summary,
        "history": history,
        "data_audit": splits.data_audit,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result
