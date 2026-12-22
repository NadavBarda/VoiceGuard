"""Unified standalone window predictors for PyTorch (CUDA/CPU) and ONNX Runtime."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

from scam_mil.model.mil_model import WindowScamClassifier


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x.astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x_clipped))).astype(np.float32)


class WindowPredictor(ABC):
    """Inference interface over standalone X-word windows (MIL pooling discarded)."""

    metadata: dict[str, Any]
    max_token_length: int

    @abstractmethod
    def predict_logits(
        self,
        window_texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(
        self,
        window_texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        logits = self.predict_logits(window_texts, batch_size=batch_size)
        return _sigmoid_np(logits)


class PyTorchWindowPredictor(WindowPredictor):
    """Runs standalone `WindowScamClassifier` on CUDA (AMP bf16) or CPU."""

    def __init__(
        self,
        model: WindowScamClassifier,
        tokenizer: Any,
        metadata: dict[str, Any],
        device: str = "auto",
        use_bf16: bool = True,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.metadata = dict(metadata)
        self.max_token_length = int(self.metadata.get("max_token_length", 128))
        self.use_bf16 = bool(
            use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        device: str = "auto",
        use_bf16: bool = True,
    ) -> PyTorchWindowPredictor:
        model, tokenizer, metadata = WindowScamClassifier.load_pretrained(
            checkpoint_dir, map_location="cpu"
        )
        if tokenizer is None:
            raise ValueError(f"Tokenizer missing in checkpoint directory: {checkpoint_dir}")
        return cls(
            model=model,
            tokenizer=tokenizer,
            metadata=metadata,
            device=device,
            use_bf16=use_bf16,
        )

    @torch.no_grad()
    def predict_logits(
        self,
        window_texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        if not window_texts:
            return np.empty((0,), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, len(window_texts), batch_size):
            batch_texts = list(window_texts[start : start + batch_size])
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_token_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            outputs.append(logits.float().cpu().numpy())

        return np.concatenate(outputs, axis=0)


class OnnxWindowPredictor(WindowPredictor):
    """Runs exported standalone ONNX window classifier on CPU (or CUDA if available)."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer: Any,
        metadata: dict[str, Any],
        providers: Sequence[str] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer = tokenizer
        self.metadata = dict(metadata)
        self.max_token_length = int(self.metadata.get("max_token_length", 128))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        chosen_providers = list(providers) if providers else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=chosen_providers,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        onnx_path: str | Path | None = None,
        use_int8: bool = False,
        providers: Sequence[str] | None = None,
    ) -> OnnxWindowPredictor:
        src = Path(checkpoint_dir)
        encoder_dir = src / "encoder"
        tokenizer = AutoTokenizer.from_pretrained(encoder_dir)
        metadata: dict[str, Any] = {}
        meta_file = src / "window_config.json"
        if meta_file.exists():
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))

        if onnx_path is None:
            candidate = src / ("model_int8.onnx" if use_int8 else "model.onnx")
            if not candidate.exists() and use_int8:
                candidate = src / "model.onnx"
            onnx_path = candidate

        if not Path(onnx_path).exists():
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path}. Run `scam-mil export-onnx` first."
            )

        return cls(
            onnx_path=onnx_path,
            tokenizer=tokenizer,
            metadata=metadata,
            providers=providers,
        )

    def predict_logits(
        self,
        window_texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        if not window_texts:
            return np.empty((0,), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, len(window_texts), batch_size):
            batch_texts = list(window_texts[start : start + batch_size])
            enc = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_token_length,
                return_tensors="np",
            )
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }
            (logits,) = self.session.run(["logits"], feed)
            outputs.append(np.asarray(logits, dtype=np.float32).reshape(-1))

        return np.concatenate(outputs, axis=0)


def load_predictor(
    checkpoint_dir: str | Path,
    backend: Literal["pytorch", "onnx", "onnx-int8"] = "pytorch",
    device: str = "auto",
    onnx_path: str | Path | None = None,
) -> WindowPredictor:
    if backend == "pytorch":
        return PyTorchWindowPredictor.from_checkpoint(checkpoint_dir, device=device)
    if backend == "onnx":
        return OnnxWindowPredictor.from_checkpoint(
            checkpoint_dir, onnx_path=onnx_path, use_int8=False
        )
    if backend == "onnx-int8":
        return OnnxWindowPredictor.from_checkpoint(
            checkpoint_dir, onnx_path=onnx_path, use_int8=True
        )
    raise ValueError(f"Unsupported backend: {backend}")
