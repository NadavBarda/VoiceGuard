"""Dataset loading, stratified/LOTO splits, MIL bag dataset, and ragged-bag collator."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from scam_mil.config import AppConfig
from scam_mil.data.asr_noise import apply_asr_noise
from scam_mil.data.preprocessing import Turn, format_turns, parse_turns
from scam_mil.data.stitching import create_stitched_benign_control, create_stitched_scam_dialogue
from scam_mil.data.windowing import Window, slice_windows


@dataclass(frozen=True)
class DialogueRecord:
    idx: int
    dialogue: str
    label: int
    type: str


@dataclass(frozen=True)
class DatasetSplits:
    train: list[DialogueRecord]
    val: list[DialogueRecord]
    test: list[DialogueRecord]


def load_scam_dialogue_splits(cfg: AppConfig) -> DatasetSplits:
    """Load `BothBosu/scam-dialogue` and build deterministic stratified or LOTO splits.

    The Hugging Face `test` split (320 rows) is kept strictly untouched as final holdout.
    """
    raw = load_dataset(cfg.data.dataset_name)
    full_train = [
        DialogueRecord(
            idx=i,
            dialogue=str(row["dialogue"]),
            label=int(row["label"]),
            type=str(row["type"]),
        )
        for i, row in enumerate(raw["train"])
    ]
    full_test = [
        DialogueRecord(
            idx=i,
            dialogue=str(row["dialogue"]),
            label=int(row["label"]),
            type=str(row["type"]),
        )
        for i, row in enumerate(raw["test"])
    ]

    if cfg.data.deduplicate_train:
        def norm(s: str) -> str:
            return " ".join(s.lower().strip().split())
        test_norm_set = {norm(r.dialogue) for r in full_test}
        seen_train: set[str] = set()
        deduped_train: list[DialogueRecord] = []
        for r in full_train:
            key = norm(r.dialogue)
            # Drop exact train duplicates and any train item that leaks into HF test
            if key in seen_train or key in test_norm_set:
                continue
            seen_train.add(key)
            deduped_train.append(r)
        full_train = deduped_train

    holdout_type = cfg.data.holdout_scam_type
    if holdout_type is not None:
        filtered_train = [r for r in full_train if r.type != holdout_type]
        if len(filtered_train) == len(full_train):
            available = sorted({r.type for r in full_train})
            raise ValueError(
                f"holdout_scam_type='{holdout_type}' not found in dataset types: {available}"
            )
        pool = filtered_train
    else:
        pool = full_train

    stratify_labels = (
        [r.type for r in pool]
        if cfg.data.stratify_by == "type"
        else [r.label for r in pool]
    )
    train_records, val_records = train_test_split(
        pool,
        test_size=cfg.data.val_ratio,
        stratify=stratify_labels,
        random_state=cfg.seed,
    )
    return DatasetSplits(
        train=list(train_records),
        val=list(val_records),
        test=full_test,
    )


class MILBagDataset(Dataset):
    """PyTorch Dataset yielding one sliced conversation bag per item."""

    def __init__(
        self,
        records: Sequence[DialogueRecord],
        cfg: AppConfig,
        is_train: bool = True,
        force_drop_tags: bool = False,
        seed: int | None = None,
    ) -> None:
        self.records = list(records)
        self.cfg = cfg
        self.is_train = is_train
        self.force_drop_tags = force_drop_tags
        self.rng = random.Random(cfg.seed if seed is None else seed)

        self._parsed_turns: list[list[Turn]] = [parse_turns(r.dialogue) for r in self.records]
        self._benign_indices: list[int] = [
            i for i, r in enumerate(self.records) if r.label == 0
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        turns = self._parsed_turns[idx]
        label = rec.label
        sample_type = rec.type
        is_stitched = False

        if self.is_train and self._benign_indices:
            if label == 1 and self.cfg.data.stitch_train_prob > 0.0:
                if self.rng.random() < self.cfg.data.stitch_train_prob:
                    host_idx = self.rng.choice(self._benign_indices)
                    stitched = create_stitched_scam_dialogue(
                        benign_turns=self._parsed_turns[host_idx],
                        scam_turns=turns,
                        rng=self.rng,
                        benign_type=self.records[host_idx].type,
                        scam_type=rec.type,
                        needle_min_words=self.cfg.data.needle_min_words,
                        needle_max_words=self.cfg.data.needle_max_words,
                        speaker_mode=self.cfg.data.speaker_mode,
                    )
                    turns = list(stitched.turns)
                    sample_type = stitched.source_type
                    is_stitched = True
            elif label == 0 and self.cfg.data.stitch_benign_control_prob > 0.0:
                if self.rng.random() < self.cfg.data.stitch_benign_control_prob:
                    diff_pool = [
                        b for b in self._benign_indices if self.records[b].type != rec.type
                    ]
                    donor_idx = self.rng.choice(diff_pool if diff_pool else self._benign_indices)
                    stitched = create_stitched_benign_control(
                        benign_a_turns=turns,
                        benign_b_turns=self._parsed_turns[donor_idx],
                        rng=self.rng,
                        type_a=rec.type,
                        type_b=self.records[donor_idx].type,
                        needle_min_words=self.cfg.data.needle_min_words,
                        needle_max_words=self.cfg.data.needle_max_words,
                        speaker_mode=self.cfg.data.speaker_mode,
                    )
                    turns = list(stitched.turns)
                    sample_type = stitched.source_type
                    is_stitched = True

        drop_tags = self.force_drop_tags
        if not drop_tags and self.is_train and self.cfg.data.speaker_tag_dropout > 0.0:
            drop_tags = self.rng.random() < self.cfg.data.speaker_tag_dropout

        formatted = format_turns(
            turns,
            speaker_mode=self.cfg.data.speaker_mode,
            drop_tags=drop_tags,
        )
        if self.is_train and self.cfg.data.asr_noise_prob > 0.0:
            if self.rng.random() < self.cfg.data.asr_noise_prob:
                noisy_text = apply_asr_noise(
                    formatted.rendered_text,
                    lowercase=True,
                    strip_punctuation=True,
                    wer=self.cfg.data.asr_wer,
                    preserve_speaker_tags=False,
                    rng=self.rng,
                )
                formatted = format_turns(
                    parse_turns(noisy_text),
                    speaker_mode="strip",
                    drop_tags=True,
                )
        windows = slice_windows(
            formatted,
            window_size=self.cfg.windowing.window_size,
            stride=self.cfg.windowing.effective_stride,
            right_align_tail=self.cfg.windowing.right_align_tail,
            min_window_words=self.cfg.windowing.min_window_words,
            jitter_ratio=self.cfg.windowing.train_jitter_ratio if self.is_train else 0.0,
            rng=self.rng if self.is_train else None,
        )
        if not windows:
            windows = [Window(0, rec.dialogue, 0, 1, 0, len(rec.dialogue))]

        return {
            "idx": rec.idx,
            "label": label,
            "type": sample_type,
            "is_stitched": is_stitched,
            "windows": windows,
            "window_texts": [w.text for w in windows],
            "formatted": formatted,
        }


class MILBagCollator:
    """Flattens ragged window bags into a single padded tensor batch plus `bag_lengths`."""

    def __init__(self, tokenizer: Any, max_token_length: int = 128) -> None:
        self.tokenizer = tokenizer
        self.max_token_length = max_token_length

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        flat_texts: list[str] = []
        bag_lengths: list[int] = []
        labels: list[float] = []

        for item in batch:
            texts = item["window_texts"]
            flat_texts.extend(texts)
            bag_lengths.append(len(texts))
            labels.append(float(item["label"]))

        encoded = self.tokenizer(
            flat_texts,
            padding=True,
            truncation=True,
            max_length=self.max_token_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "bag_lengths": torch.tensor(bag_lengths, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.float32),
            "indices": [item["idx"] for item in batch],
            "types": [item["type"] for item in batch],
            "is_stitched": [item["is_stitched"] for item in batch],
            "windows": [item["windows"] for item in batch],
            "formatted": [item["formatted"] for item in batch],
        }
