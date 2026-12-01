"""Standalone WindowScamClassifier (for inference/ONNX) and MILScamDetector wrapper."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig

from scam_mil.config import ModelConfig
from scam_mil.model.pooling import MILPooling, build_pooling


@dataclass
class MILForwardOutput:
    bag_logits: torch.Tensor
    flat_window_logits: torch.Tensor
    per_bag_logits: list[torch.Tensor]
    per_bag_weights: list[torch.Tensor]


class WindowScamClassifier(nn.Module):
    """Standalone transformer encoder + linear head predicting scam logit per window.

    Contains ZERO pooling logic so it can be deployed directly on live X-word streams
    or exported directly to ONNX after MIL training completes.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(hidden_size)
        self.dropout_prob = float(dropout)
        self.dropout = nn.Dropout(self.dropout_prob)
        self.classifier = nn.Linear(self.hidden_size, 1)

    @classmethod
    def from_backbone(
        cls,
        backbone_name: str,
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
    ) -> WindowScamClassifier:
        config = AutoConfig.from_pretrained(backbone_name)
        try:
            encoder = AutoModel.from_pretrained(
                backbone_name, config=config, dtype=torch.float32
            )
        except TypeError:
            encoder = AutoModel.from_pretrained(
                backbone_name, config=config, torch_dtype=torch.float32
            )
        encoder = encoder.float()
        if gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()
        return cls(
            encoder=encoder,
            hidden_size=int(config.hidden_size),
            dropout=dropout,
        )

    @classmethod
    def from_hf_config(
        cls,
        hf_config: PretrainedConfig,
        dropout: float = 0.1,
    ) -> WindowScamClassifier:
        """Instantiate with random weights from a HF config (used for fast offline tests)."""
        encoder = AutoModel.from_config(hf_config)
        return cls(
            encoder=encoder,
            hidden_size=int(hf_config.hidden_size),
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state  # (B, L, H)
        mask = attention_mask.unsqueeze(-1).to(dtype=token_embeddings.dtype)  # (B, L, 1)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)  # (B,)
        return logits

    def save_pretrained(
        self,
        save_dir: str | Path,
        tokenizer: Any | None = None,
        metadata: dict[str, Any] | None = None,
        save_dtype: torch.dtype | None = None,
    ) -> Path:
        out_dir = Path(save_dir)
        encoder_dir = out_dir / "encoder"
        encoder_dir.mkdir(parents=True, exist_ok=True)

        # Remove stale weight shards before writing to avoid 2x temporary disk spikes.
        for stale in ("model.safetensors", "pytorch_model.bin"):
            stale_path = encoder_dir / stale
            if stale_path.exists():
                stale_path.unlink()

        if save_dtype is not None:
            orig_dtype = next(self.encoder.parameters()).dtype
            self.encoder.to(dtype=save_dtype)
            try:
                self.encoder.save_pretrained(encoder_dir)
            finally:
                self.encoder.to(dtype=orig_dtype)
        else:
            self.encoder.save_pretrained(encoder_dir)

        if tokenizer is not None:
            tokenizer.save_pretrained(encoder_dir)

        torch.save(
            {
                "classifier_state_dict": self.classifier.state_dict(),
                "hidden_size": self.hidden_size,
                "dropout": self.dropout_prob,
            },
            out_dir / "head.pt",
        )

        meta_payload = dict(metadata or {})
        meta_payload.setdefault("hidden_size", self.hidden_size)
        meta_payload.setdefault("dropout", self.dropout_prob)
        with (out_dir / "window_config.json").open("w", encoding="utf-8") as fh:
            json.dump(meta_payload, fh, indent=2)

        return out_dir

    @classmethod
    def load_pretrained(
        cls,
        save_dir: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple[WindowScamClassifier, Any, dict[str, Any]]:
        src = Path(save_dir)
        encoder_dir = src / "encoder"
        try:
            encoder = AutoModel.from_pretrained(encoder_dir, dtype=torch.float32)
        except TypeError:
            encoder = AutoModel.from_pretrained(encoder_dir, torch_dtype=torch.float32)
        encoder = encoder.float()
        head_ckpt = torch.load(src / "head.pt", map_location=map_location, weights_only=True)
        model = cls(
            encoder=encoder,
            hidden_size=int(head_ckpt["hidden_size"]),
            dropout=float(head_ckpt["dropout"]),
        )
        model.classifier.load_state_dict(head_ckpt["classifier_state_dict"])

        tokenizer = None
        if (encoder_dir / "tokenizer_config.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(encoder_dir)

        metadata: dict[str, Any] = {}
        meta_path = src / "window_config.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                metadata = json.load(fh)

        return model, tokenizer, metadata

    def save_single_file(
        self,
        output_path: str | Path,
        metadata: dict[str, Any] | None = None,
        save_dtype: torch.dtype | None = torch.bfloat16,
    ) -> Path:
        """Save all standalone WindowScamClassifier weights (encoder + linear head) into ONE file.

        Supports `.safetensors` (zero-pickle portable weights + JSON metadata header)
        and `.pt` (weights + encoder config + window metadata).
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        raw_sd = self.state_dict()
        tensors: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            t = v.detach().cpu().contiguous()
            if save_dtype is not None and t.is_floating_point() and not k.startswith("classifier."):
                t = t.to(dtype=save_dtype)
            tensors[k] = t

        meta_payload = dict(metadata or {})
        meta_payload["hidden_size"] = self.hidden_size
        meta_payload["dropout"] = self.dropout_prob
        meta_payload["saved_dtype"] = str(save_dtype or "fp32")

        if out.suffix.lower() == ".safetensors":
            encoder_cfg_json = self.encoder.config.to_json_string()
            st_meta = {
                "window_config_json": json.dumps(meta_payload),
                "encoder_config_json": encoder_cfg_json,
                "model_type": "WindowScamClassifier",
            }
            safetensors_save_file(tensors, str(out), metadata=st_meta)
        else:
            bundle = {
                "model_type": "WindowScamClassifier",
                "state_dict": tensors,
                "encoder_config": self.encoder.config.to_dict(),
                "window_config": meta_payload,
            }
            torch.save(bundle, out)
        return out

    @classmethod
    def load_single_file(
        cls,
        weights_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple[WindowScamClassifier, dict[str, Any]]:
        """Reload standalone WindowScamClassifier directly from a single `.safetensors` or `.pt` file."""
        src = Path(weights_path)
        if src.suffix.lower() == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(src), framework="pt", device=str(map_location)) as handle:
                st_meta = handle.metadata() or {}
            state_dict = safetensors_load_file(str(src), device=str(map_location))
            enc_cfg_dict = json.loads(st_meta["encoder_config_json"])
            meta = json.loads(st_meta["window_config_json"])
        else:
            bundle = torch.load(src, map_location=map_location, weights_only=False)
            state_dict = bundle["state_dict"]
            enc_cfg_dict = bundle["encoder_config"]
            meta = dict(bundle.get("window_config", {}))

        cfg_copy = dict(enc_cfg_dict)
        model_type = cfg_copy.pop("model_type")
        hf_config = AutoConfig.for_model(model_type, **cfg_copy)
        model = cls.from_hf_config(hf_config, dropout=float(meta.get("dropout", 0.1)))
        fp32_sd = {
            k: (v.float() if v.is_floating_point() else v) for k, v in state_dict.items()
        }
        model.load_state_dict(fp32_sd, strict=True)
        return model, meta


class MILScamDetector(nn.Module):
    """Training wrapper combining WindowScamClassifier + pluggable MIL pooling.

    Chunks large flattened window batches (`max_windows_per_chunk`) to prevent GPU
    OOM on 8 GB cards regardless of `(window_size, stride)` settings.
    """

    def __init__(
        self,
        window_classifier: WindowScamClassifier,
        pooling: MILPooling,
        max_windows_per_chunk: int = 32,
    ) -> None:
        super().__init__()
        self.window_classifier = window_classifier
        self.pooling = pooling
        self.max_windows_per_chunk = max(1, int(max_windows_per_chunk))

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> MILScamDetector:
        classifier = WindowScamClassifier.from_backbone(
            backbone_name=cfg.backbone,
            dropout=cfg.dropout,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        pooling = build_pooling(cfg)
        return cls(
            window_classifier=classifier,
            pooling=pooling,
            max_windows_per_chunk=cfg.max_windows_per_chunk,
        )

    def encode_windows(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        total = input_ids.size(0)
        if total <= self.max_windows_per_chunk:
            return self.window_classifier(input_ids, attention_mask)

        chunks: list[torch.Tensor] = []
        for start in range(0, total, self.max_windows_per_chunk):
            end = start + self.max_windows_per_chunk
            chunks.append(
                self.window_classifier(
                    input_ids[start:end],
                    attention_mask[start:end],
                )
            )
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bag_lengths: torch.Tensor | list[int],
    ) -> MILForwardOutput:
        flat_logits = self.encode_windows(input_ids, attention_mask)
        pooled = self.pooling(flat_logits, bag_lengths)
        return MILForwardOutput(
            bag_logits=pooled.bag_logits,
            flat_window_logits=flat_logits,
            per_bag_logits=pooled.per_bag_logits,
            per_bag_weights=pooled.per_bag_weights,
        )
