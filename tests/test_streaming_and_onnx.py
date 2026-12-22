"""Tests for StreamingScamDetector hysteresis/buffer behavior and tiny ONNX export parity."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers import DebertaV2Config

from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import WindowPredictor
from scam_mil.inference.streaming import StreamingScamDetector
from scam_mil.model.mil_model import WindowScamClassifier


class _KeywordMockPredictor(WindowPredictor):
    def __init__(self) -> None:
        self.metadata = {
            "window_size": 10,
            "stride": 4,
            "min_window_words": 5,
            "speaker_mode": "keep",
            "high_threshold": 0.75,
            "low_threshold": 0.45,
        }
        self.max_token_length = 64

    def predict_logits(self, window_texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        scores = []
        for txt in window_texts:
            low = txt.lower()
            if "giftcard" in low:
                scores.append(3.0)   # sigmoid ~ 0.95 -> high spike
            elif "verify" in low:
                scores.append(0.3)   # sigmoid ~ 0.57 -> borderline (>= low_threshold)
            else:
                scores.append(-3.0)  # sigmoid ~ 0.05 -> benign
        return np.asarray(scores, dtype=np.float32)


class _DummyTokenizer:
    """Minimal fast tokenizer compatible with WindowScamClassifier ONNX export test."""

    def __call__(self, texts, padding=True, truncation=True, max_length=32, return_tensors="pt"):
        encoded = [[(abs(hash(w)) % 200) + 2 for w in t.split()[:max_length]] for t in texts]
        seq_len = max(max(len(x) for x in encoded), 1)
        ids = []
        masks = []
        for seq in encoded:
            pad_n = seq_len - len(seq)
            ids.append(seq + [0] * pad_n)
            masks.append([1] * len(seq) + [0] * pad_n)
        if return_tensors == "np":
            return {
                "input_ids": np.asarray(ids, dtype=np.int64),
                "attention_mask": np.asarray(masks, dtype=np.int64),
            }
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def save_pretrained(self, save_dir):
        pass


def test_streaming_detector_high_spike_and_sustained_alert():
    pred = _KeywordMockPredictor()
    det = StreamingScamDetector(
        predictor=pred,
        window_size=10,
        stride=4,
        high_threshold=0.75,
        low_threshold=0.45,
        consecutive_windows=2,
        cooldown_windows=1,
    )

    # 12 benign words -> 1st evaluation at 10 words, no alert.
    ev1 = det.feed("caller: hello how are you doing today my good friend thank you very")
    assert len(ev1) == 1
    assert not ev1[0].alert

    # Inject a high-spike scam word -> triggers immediate alert.
    ev2 = det.feed("much now buy giftcard right now")
    assert any(e.alert and "high_spike" in (e.alert_reason or "") for e in ev2)

    # Reset and test sustained consecutive alert on borderline `verify` cues.
    det.reset()
    stream = (
        "caller: hello this is support please verify account details right now "
        "we need to verify everything again very quickly today"
    )
    events = det.feed(stream)
    tail = det.flush()
    if tail:
        events.append(tail)
    assert any(e.alert and "sustained" in (e.alert_reason or "") for e in events)


def test_scan_conversation():
    pred = _KeywordMockPredictor()
    det = StreamingScamDetector(predictor=pred, window_size=10, stride=4)
    res = det.scan_conversation(
        "caller: hello friend how is your afternoon going today "
        "receiver: fine thanks caller: buy giftcard immediately please"
    )
    assert res.is_scam
    assert res.max_prob > 0.90
    assert res.peak_window is not None
    assert "giftcard" in res.peak_window.text


def test_tiny_model_onnx_export_fp32_and_int8_parity(tmp_path: Path, monkeypatch):
    torch.manual_seed(42)
    cfg = DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    model = WindowScamClassifier.from_hf_config(cfg, dropout=0.0)
    ckpt = tmp_path / "tiny_ckpt"
    model.save_pretrained(ckpt, metadata={"window_size": 10, "max_token_length": 32})

    dummy_tok = _DummyTokenizer()
    orig_load = WindowScamClassifier.load_pretrained

    def _patched_load(save_dir, map_location="cpu"):
        m, _, meta = orig_load(save_dir, map_location=map_location)
        return m, dummy_tok, meta

    monkeypatch.setattr(WindowScamClassifier, "load_pretrained", classmethod(lambda cls, s, map_location="cpu": _patched_load(s, map_location)))

    report = export_window_classifier_to_onnx(
        checkpoint_dir=ckpt,
        quantize_int8=True,
        opset=17,
        sample_windows=[
            "caller: hello is this john",
            "caller: social security number suspended",
            "caller: package delivery today at two",
            "caller: pay with gift cards immediately",
        ],
        run_benchmark=False,
    )
    assert Path(report["fp32_path"]).exists()
    assert Path(report["int8_path"]).exists()
    assert report["parity_fp32"]["max_abs_logit_diff"] < 1e-4
    assert report["parity_fp32"]["max_abs_prob_diff"] < 1e-4
