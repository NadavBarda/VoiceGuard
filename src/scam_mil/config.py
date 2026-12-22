"""Typed configuration schema, YAML loading, and CLI dot-notation overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from scam_mil.data.multi_corpus import MultiCorpusConfig
from scam_mil.evaluation.asr_eval import ASRBenchConfig
from scam_mil.verifier.cascade import Stage2Config


class DataConfig(BaseModel):
    dataset_name: str = "BothBosu/scam-dialogue"
    val_ratio: float = Field(default=0.15, gt=0.0, lt=0.5)
    stratify_by: str = "type"
    deduplicate_train: bool = True
    holdout_scam_type: str | None = None
    speaker_mode: Literal["keep", "strip", "caller_only"] = "keep"
    speaker_tag_dropout: float = Field(default=0.35, ge=0.0, le=1.0)
    asr_noise_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    asr_wer: float = Field(default=0.10, ge=0.0, le=0.5)
    stitch_train_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    stitch_benign_control_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    needle_min_words: int = Field(default=45, ge=10)
    needle_max_words: int = Field(default=110, ge=20)
    val_needle_pos: int = Field(default=100, ge=1)
    val_needle_neg: int = Field(default=100, ge=1)
    test_needle_pos: int = Field(default=150, ge=1)
    test_needle_neg: int = Field(default=150, ge=1)

    @model_validator(mode="after")
    def _validate_needle_bounds(self) -> DataConfig:
        if self.needle_max_words < self.needle_min_words:
            raise ValueError("needle_max_words must be >= needle_min_words")
        return self


class WindowingConfig(BaseModel):
    window_size: int = Field(default=50, ge=5)
    stride: int | None = Field(default=20, ge=1)
    stride_ratio: float = Field(default=0.4, gt=0.0, le=1.0)
    min_window_words: int = Field(default=10, ge=1)
    right_align_tail: bool = True
    train_jitter_ratio: float = Field(default=0.20, ge=0.0, le=0.5)
    max_token_length: int = Field(default=128, ge=16)

    @property
    def effective_stride(self) -> int:
        if self.stride is not None:
            return max(1, min(self.stride, self.window_size))
        return max(1, int(round(self.window_size * self.stride_ratio)))

    @model_validator(mode="after")
    def _auto_scale_tokens(self) -> WindowingConfig:
        # Ensure tokenizer budget scales cleanly when user increases window_size X.
        jittered_max_words = int(round(self.window_size * (1.0 + self.train_jitter_ratio)))
        recommended_tokens = int(jittered_max_words * 2.2) + 24
        if self.max_token_length < recommended_tokens:
            self.max_token_length = min(512, recommended_tokens)
        return self


class ModelConfig(BaseModel):
    backbone: str = "microsoft/deberta-v3-small"
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    pooling: Literal["lse", "topk", "max", "noisy_or"] = "lse"
    lse_temperature: float = Field(default=3.0, gt=0.0)
    lse_normalize_by_bag_size: bool = True
    topk: int = Field(default=2, ge=1)
    max_windows_per_chunk: int = Field(default=32, ge=1)
    gradient_checkpointing: bool = False


class LossConfig(BaseModel):
    neg_instance_weight: float = Field(default=0.30, ge=0.0)
    pos_sparsity_weight: float = Field(default=0.05, ge=0.0)


class TrainingConfig(BaseModel):
    epochs: int = Field(default=8, ge=1)
    batch_size_bags: int = Field(default=4, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    encoder_lr: float = Field(default=2.5e-5, gt=0.0)
    head_lr: float = Field(default=1.0e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    early_stopping_patience: int = Field(default=3, ge=1)
    num_workers: int = Field(default=0, ge=0)


class InferenceConfig(BaseModel):
    high_threshold: float = Field(default=0.70, gt=0.0, lt=1.0)
    low_threshold: float = Field(default=0.45, gt=0.0, lt=1.0)
    consecutive_windows: int = Field(default=2, ge=1)
    cooldown_windows: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> InferenceConfig:
        if self.low_threshold > self.high_threshold:
            raise ValueError("low_threshold must be <= high_threshold")
        return self


class AppConfig(BaseModel):
    seed: int = 42
    output_dir: str = "runs/default_x50"
    data: DataConfig = Field(default_factory=DataConfig)
    windowing: WindowingConfig = Field(default_factory=WindowingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    multi_corpus: MultiCorpusConfig = Field(default_factory=MultiCorpusConfig)
    asr_bench: ASRBenchConfig = Field(default_factory=ASRBenchConfig)
    stage2: Stage2Config = Field(default_factory=Stage2Config)


def _set_nested(mapping: dict[str, Any], dotted_key: str, raw_value: str) -> None:
    keys = dotted_key.split(".")
    cursor = mapping
    for part in keys[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[keys[-1]] = yaml.safe_load(raw_value)


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
) -> AppConfig:
    """Load YAML config and apply optional `key.subkey=value` overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected 'section.key=value'")
        key, value = item.split("=", 1)
        _set_nested(raw, key.strip(), value.strip())

    return AppConfig.model_validate(raw)


def save_config(cfg: AppConfig, path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False)
